"""Student and teacher objectives, Eqs. (30)-(32)."""

import torch

from .augment import strong_view
from .cb import cross_guidance_loss, symmetric_kl_loss
from .dpl import short_term_contrastive_loss
from .plf import (
    confidence_threshold,
    filter_pseudo_labels,
    interior_mask,
    pseudo_label_loss,
)
from .probability import class_probabilities
from .sampling import sample_subclasses
from .supervised import StructureLoss


def dual_term_loss(
    embeddings,
    probabilities,
    targets,
    valid,
    student_prob,
    prototype_prob,
    reliable,
    args,
):
    subclasses = sample_subclasses(
        embeddings,
        probabilities,
        targets,
        num_subclasses=args.subclasses,
        valid_mask=valid,
    )
    loss_tcl = short_term_contrastive_loss(subclasses)
    loss_proto_kl = (
        symmetric_kl_loss(student_prob, prototype_prob, reliable, 10)
        if prototype_prob is not None
        else 0
    )
    return loss_tcl + args.lambda_proto * loss_proto_kl


def cross_branch_loss(
    student_prob, prototype_prob, teacher_prob, labels, reliable, args
):
    loss_cg = (
        cross_guidance_loss(student_prob, prototype_prob, labels, args.cg_threshold, 10)
        if prototype_prob is not None
        else 0
    )
    loss_kl = symmetric_kl_loss(student_prob, teacher_prob, reliable, 10)
    return args.lambda_cg * loss_cg + args.lambda_kl * loss_kl


@torch.no_grad()
def update_teacher(student, teacher, step, decay):
    decay = min(decay, 1 - 1 / (step + 1))
    for target, source in zip(teacher.parameters(), student.parameters()):
        target.lerp_(source, 1 - decay)


def train_step(student, teacher, memory, optimizer, images, masks, epoch, step, args):
    """The sampler always places the two labeled images first."""
    use_plf = args.variant in ("I", "II", "IV")
    use_cb = args.variant in ("II", "IV")
    use_dpl = args.variant in ("III", "IV")
    project = use_cb or use_dpl
    active = epoch > args.warmup
    optimizer.zero_grad(set_to_none=True)
    labeled = student(images[:2], project=project)
    if project:
        labeled_logits, labeled_features, _ = labeled
    else:
        labeled_logits = labeled
    supervised = StructureLoss()(labeled_logits.sigmoid(), masks[:2])
    loss_u = loss_dpl = loss_cb = supervised.new_zeros(())
    if use_plf or project:
        weak = images[2:]
        with torch.no_grad():
            teacher_prob = class_probabilities(teacher(weak))
            if use_plf:
                labels, weights, reliable = filter_pseudo_labels(
                    teacher_prob, confidence_threshold(step, args), args.tau_h
                )
                reliable = reliable & interior_mask(labels, args.boundary_radius)
            else:
                labels = teacher_prob.argmax(dim=1, keepdim=True)
                reliable = torch.ones_like(labels, dtype=torch.bool)
        prototypes = memory.prototypes_for_logits() if project and active else None
        result = student(strong_view(weak), project=project, prototypes=prototypes)
        if project:
            logits, features, prototype_prob = result
        else:
            logits = result
        if use_plf:
            loss_u = pseudo_label_loss(logits, labels, weights, reliable)
        if project and active:
            student_prob = class_probabilities(logits)
            if use_dpl:
                loss_dpl = dual_term_loss(
                    torch.cat((labeled_features, features)),
                    torch.cat((class_probabilities(labeled_logits), student_prob)),
                    torch.cat((masks[:2], labels.float())),
                    torch.cat((torch.ones_like(masks[:2], dtype=torch.bool), reliable)),
                    student_prob,
                    prototype_prob,
                    reliable,
                    args,
                )
            if use_cb:
                loss_cb = cross_branch_loss(
                    student_prob, prototype_prob, teacher_prob, labels, reliable, args
                )

    ramp = args.consistency * gaussian_ramp(epoch)
    total = supervised + ramp * (
        args.lambda_u * loss_u + args.lambda_dpl * loss_dpl + args.lambda_cb * loss_cb
    )
    if not torch.isfinite(total):
        raise FloatingPointError(f"Non-finite loss at step {step}")
    total.backward()
    optimizer.step()
    update_teacher(student, teacher, step, args.ema_decay)
    if project:
        memory.update(labeled_features, masks[:2], min_pixels=10)
        memory.update(features, labels, valid_mask=reliable, min_pixels=10)
    return torch.stack((total, supervised, loss_u, loss_dpl, loss_cb)).detach()


def gaussian_ramp(epoch):
    import math

    return math.exp(-5 * (1 - min(epoch / 200, 1)) ** 2)
