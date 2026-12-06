"""CPU reference for the EP16 Smooth Dispatch ST (outside the timed graph)."""


def make_smooth(mode, experts, hidden):
    import torch

    rows = 1 if mode == "shared" else experts
    expert = torch.arange(rows, dtype=torch.int32)[:, None]
    col = torch.arange(hidden, dtype=torch.int32)[None, :]
    value = 0.5 + ((expert * 5 + col * 3) % 17).to(torch.float32) / 16
    return torch.where((col + expert) % 7 == 0, -value, value).contiguous()


def quantize_reference(x, smooth):
    """Mirror PR74 operation order, including two separately rounded divisions."""
    import torch

    product = x.float() * smooth
    maximum = product.abs().amax(dim=1, keepdim=True)
    active = maximum > 0
    alpha = torch.where(active, 127.0 / maximum, torch.zeros_like(maximum))
    scale = torch.where(active, 1.0 / alpha, torch.zeros_like(alpha))
    if not bool(torch.isfinite(product).all() and torch.isfinite(alpha).all()):
        raise ValueError("Smooth ST fixture exceeds finite PR74 quantization domain")
    quantized = torch.round(product * alpha).to(torch.int32).to(torch.float16).to(torch.int8)
    return quantized, scale


def verify_smooth_dispatch(recv, entries, args, world, m, payload):
    import torch

    if not isinstance(recv, tuple) or len(recv) != 2:
        raise AssertionError("Smooth Dispatch must return INT8 and row scales")
    values, scales = recv
    exact = bool(args.do_cpu_sync) and not args.without_buffer_group
    count = sum(map(len, entries))
    rows = count if exact else world * m * min(args.num_topk, args.num_experts // world)
    if values.dtype != torch.int8 or tuple(values.shape) != (rows, args.hidden):
        raise AssertionError("Smooth INT8 layout mismatch")
    if scales.dtype != torch.float32 or tuple(scales.shape) != (rows, 1):
        raise AssertionError("Smooth row scale layout mismatch")
    table = make_smooth(args.smooth, args.num_experts, args.hidden)
    offset = 0
    for local_expert, identities in enumerate(entries):
        n = len(identities)
        if n:
            sources, tokens = zip(*identities)
            x = payload(sources, tokens, args.hidden, torch.bfloat16)
            expert = args.trace_rank * (args.num_experts // world) + local_expert
            expected, expected_scales = quantize_reference(x, table[0:1] if args.smooth == "shared" else table[expert:expert + 1])
            # q preserves expert/source/token ordering: do not recover identity
            # from quantized hidden bytes or sort away a row-association defect.
            actual = values[offset:offset + n].cpu()
            actual_scales = scales[offset:offset + n].cpu().contiguous()
            if not torch.equal(actual, expected):
                raise AssertionError(f"Smooth INT8 content/order mismatch for expert {expert}")
            if not torch.equal(actual_scales.view(torch.int32), expected_scales.view(torch.int32)):
                raise AssertionError(f"Smooth dequant scale bits/order mismatch for expert {expert}")
        offset += n
