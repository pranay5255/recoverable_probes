from contextlib import ExitStack


def extract_native(model, arguments, position):
    import torch

    vectors = []

    def hook(_layer, _args, output):
        vectors.append(output[0, position].detach().clone())

    with ExitStack() as stack, torch.inference_mode():
        for layer in model.model.layers:
            handle = layer.register_forward_hook(hook)
            stack.callback(handle.remove)
        logits = model(**arguments).logits
    return torch.stack(vectors), logits
