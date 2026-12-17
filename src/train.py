import torch
import torch.nn.functional as F

if __package__:
    from .data import decode, encode, get_batch, vocab_size
    from .device import device
    from .model import MiniLLM
else:
    from data import decode, encode, get_batch, vocab_size
    from device import device
    from model import MiniLLM

config = {
    "vocab_size": vocab_size,
    "d_model": 256,
    "n_layers": 4,
    "n_heads": 8,
    "n_kv_heads": 2,
    "ffn_hidden_dim": 680,
    "max_seq_len": 256,
}

model = MiniLLM(**config).to(device)

total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

print("=" * 50)
print("  MODEL SUMMARY")
print("=" * 50)
print(f"  Vocabulary:      {config['vocab_size']}")
print(f"  Embedding dim:   {config['d_model']}")
print(f"  Layers:          {config['n_layers']}")
print(f"  Query heads:     {config['n_heads']}")
print(
    f"  KV heads:        {config['n_kv_heads']} "
    f"(GQA ratio: {config['n_heads'] // config['n_kv_heads']}:1)"
)
print(f"  FFN hidden dim:  {config['ffn_hidden_dim']}")
print(f"  Context length:  {config['max_seq_len']}")
print(f"  Head dim:        {config['d_model'] // config['n_heads']}")
print(f"{'=' * 50}")
print(f"  Total parameters:     {total_params:,}")
print(f"  Trainable parameters: {trainable_params:,}")
print(f"  Model size (approx):  {total_params * 4 / 1e6:.1f} MB (float32)")
print(f"{'=' * 50}")

# --- Training Hyperparameters ---
BATCH_SIZE = 64
CONTEXT_LEN = config["max_seq_len"]
LEARNING_RATE = 3e-4
MAX_STEPS = 3000
EVAL_INTERVAL = 250
EVAL_STEPS = 20
LOG_INTERVAL = 50

optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)


@torch.no_grad()
def estimate_loss():
    """Estimate loss on train and val splits."""
    was_training = model.training
    model.eval()
    out = {}
    try:
        for split in ("train", "val"):
            losses = []
            for _ in range(EVAL_STEPS):
                xb, yb = get_batch(split, BATCH_SIZE, CONTEXT_LEN)
                _, loss = model(xb, yb)
                if loss is None:
                    raise RuntimeError("model did not return a loss for labeled batches")
                losses.append(loss.item())
            out[split] = sum(losses) / len(losses)
    finally:
        model.train(was_training)
    return out


@torch.no_grad()
def generate(model, prompt, max_new_tokens=500, temperature=0.8):
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative")
    if temperature <= 0:
        raise ValueError("temperature must be positive")

    tokens = torch.tensor(encode(prompt), dtype=torch.long, device=device).unsqueeze(0)
    if tokens.shape[1] == 0 and max_new_tokens:
        raise ValueError("prompt must not be empty")

    was_training = model.training
    model.eval()
    try:
        for _ in range(max_new_tokens):
            context = tokens[:, -config["max_seq_len"]:]
            logits, _ = model(context)
            logits = logits[:, -1, :] / temperature
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            tokens = torch.cat([tokens, next_token], dim=1)
    finally:
        model.train(was_training)

    return decode(tokens[0].tolist())


def train():
    model.train()
    for step in range(1, MAX_STEPS + 1):
        xb, yb = get_batch("train", BATCH_SIZE, CONTEXT_LEN)
        _, loss = model(xb, yb)
        if loss is None:
            raise RuntimeError("model did not return a loss for labeled batches")

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step % LOG_INTERVAL == 0:
            print(f"step {step:4d}: train loss {loss.item():.4f}", flush=True)

        if step % EVAL_INTERVAL == 0:
            losses = estimate_loss()
            print(
                f"step {step:4d}: eval train loss {losses['train']:.4f}, "
                f"val loss {losses['val']:.4f}",
                flush=True,
            )

    if MAX_STEPS % EVAL_INTERVAL:
        losses = estimate_loss()
        print(
            f"final eval: train loss {losses['train']:.4f}, "
            f"val loss {losses['val']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    train()

    prompt = "ROMEO:"

    print("=" * 60)
    print(f"  PROMPT: {prompt!r}")
    print("=" * 60)

    for temp in (0.5, 0.8, 1.0, 1.2):
        print(f"\n{'_' * 60}")
        print(f"  Temperature = {temp}")
        print(f"{'_' * 60}")
        output = generate(model, prompt, max_new_tokens=300, temperature=temp)
        print(output)
