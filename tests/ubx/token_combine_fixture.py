"""Real Dispatch adapter for the opt-in token-ready 4x4 experiment."""
from wave_combine_fixture import WaveAdapter


def prepare_token(buffer, handle, expert, output_bs, reference, routes, args, rank):
    import torch
    from deep_ep._runtime import runtime_of
    from deep_ep._native import require_native
    from deep_ep.ep16_token import TokenCombine

    runtime = runtime_of(buffer)
    if rank != handle.rank or output_bs != handle.num_tokens or expert.dtype != torch.bfloat16:
        raise ValueError('token fixture rank/BS/BF16 mismatch')
    if len(routes) != 16 or len(routes[rank]) != output_bs:
        raise ValueError('token fixture requires sixteen ranks')
    token = TokenCombine.from_dispatch(
        require_native('token_combine_fixture'), runtime.native, runtime.stream,
        handle, lambda snapshot: reference.host_gather(args, snapshot, 'token.metadata'))
    try:
        rows = int(handle.expert_recv_counts.detach().cpu().sum().item())
        if not 0 <= rows <= min(65536, expert.shape[0]):
            raise ValueError('invalid actual expert row count')
        registered = token.allocate_registered_expert_view(rows)
        output = torch.empty((output_bs, 3584), dtype=torch.bfloat16, device=expert.device)
        torch.npu.synchronize()
        with torch.npu.stream(runtime.stream):
            registered.copy_(expert[:rows])
        runtime.stream.synchronize()
        return WaveAdapter(token, registered, output, runtime.stream)
    except Exception:
        runtime.stream.synchronize()
        token._prepared = None
        raise
